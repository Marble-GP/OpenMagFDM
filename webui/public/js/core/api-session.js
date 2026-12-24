// Login session of a shared server: adds the CSRF header to fetch, shows the account in the header.

export const ApiSession = (() => {
    const originalFetch = window.fetch.bind(window);
    let identity = null;
    // Come back to this page after the login.
    const login = () => location.replace('/login.html?next=' + encodeURIComponent(location.pathname + location.search));
    const ready = originalFetch('/api/auth/me').then(async response=>{
        if(response.status===401){login();throw Error('Login required');}
        if(!response.ok)throw Error('Session unavailable');
        identity=await response.json();
        if(identity.mode==='shared'){
            let workspace;try{workspace=sessionStorage.getItem('omfdm.workspace');}catch{}
            if(!identity.workspaces.includes(workspace))workspace=identity.workspaces[0];
            identity.workspace=workspace || null;
        }
        return identity;
    });
    window.fetch=async(input,options={})=>{
        const session=await ready;
        const url=new URL(typeof input==='string'?input:input.url,location.href);
        if(url.origin===location.origin&&session.mode==='shared'&&!['GET','HEAD','OPTIONS'].includes((options.method||input.method||'GET').toUpperCase())){
            const headers=new Headers(options.headers||input.headers);headers.set('X-CSRF-Token',session.csrf);options={...options,headers};
        }
        const response=await originalFetch(input,options);
        if(response.status===401&&session.mode==='shared')login();
        return response;
    };
    const node=(tag,text,className)=>{const element=document.createElement(tag);if(text!==undefined)element.textContent=text;if(className)element.className=className;return element;};
    // On a shared server the header has the workspaces of the user and their account.
    function mount(){
        const session=identity;if(session.mode!=='shared')return;
        const parts=[];
        if(session.workspaces.length>1){
            const choice=node('label','Workspace '),select=node('select');select.title='Workspace';
            for(const workspace of session.workspaces){const option=node('option',workspace);option.value=workspace;select.append(option);}
            select.value=session.workspace;
            select.onchange=()=>{sessionStorage.setItem('omfdm.workspace',select.value);location.reload();};
            choice.append(select);parts.push(choice);
        }else parts.push(node('span',session.workspace?`Workspace ${session.workspace}`:'No workspace assigned. Ask the administrator.'));
        const menu=node('details',undefined,'menu menu-right'),panel=node('div',undefined,'menu-panel');
        menu.append(node('summary',session.name),panel);
        const change=node('button','Change password…'),form=node('form',undefined,'account-form'),inputs=[];
        change.type='button';change.dataset.keep='';form.hidden=true;
        for(const [labelText,autocomplete] of [['Current password','current-password'],['New password (12 characters or more)','new-password'],['New password again','new-password']]){
            const label=node('label',labelText),input=node('input');
            input.type='password';input.autocomplete=autocomplete;input.required=true;label.append(input);form.append(label);inputs.push(input);
        }
        const save=node('button','Save and sign out','btn-primary'),status=node('p');
        save.type='submit';save.dataset.keep='';status.setAttribute('role','status');form.append(save,status);
        change.onclick=()=>{form.hidden=!form.hidden;if(!form.hidden)inputs[0].focus();};
        form.onsubmit=async event=>{
            event.preventDefault();if(inputs[1].value!==inputs[2].value){status.textContent='The two new passwords differ.';return;}
            save.disabled=true;status.textContent='Saving…';
            try {
                const response=await fetch('/api/auth/password',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({currentPassword:inputs[0].value,password:inputs[1].value})});
                const data=await response.json();if(!response.ok)throw Error(data.error||'The password was not changed');
                inputs.forEach(input=>input.value='');location.replace('/login.html');
            }catch(error){status.textContent=error.message;}finally{save.disabled=false;}
        };
        const logout=node('button','Sign out');logout.type='button';
        logout.onclick=async()=>{await fetch('/api/auth/logout',{method:'POST'});location.replace('/login.html');};
        panel.append(node('p',`Signed in as ${session.name}, ${session.role}`),change,form,logout);
        document.getElementById('workspaceUser').replaceChildren(...parts,menu);
    }
    return {ready,mount,get identity(){return identity;}};
})();
