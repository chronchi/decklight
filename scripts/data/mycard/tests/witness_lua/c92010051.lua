-- ADR 0013 later-legal-action fixture (D2 reader): an activatable hand spell whose activation
-- condition is a direct Lua-state read. The flag is written only by the D1 public predicate of
-- c92010001 inside the witness query; no engine refresh writes it, and this script never writes.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetCondition(s.cond)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.cond(e,tp,eg,ep,ev,re,r,rp)
	return PW_FLAG ~= nil
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
end
